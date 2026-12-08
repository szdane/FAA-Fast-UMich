import json
import math
from pathlib import Path
import sys
import uuid
import numpy as np
import pandas as pd
from gurobipy import GRB, Model

repo=Path(__file__).resolve().parents[6]
base=repo/'3_MILP_Serra/2.1_MILP/2.1.2_MILP'
sys.path.insert(0,str(base))
import milp_multiple_Debug_SI as si
from capsule_warm_start import apply_start, shared_variables
from capsule_geometry_si import build_segment, add_capsule
from square_validation import validate, active_corner_minimum

source_dir=repo/'3_MILP_Serra/2.3_Outputs_and_Results/square_experiments/si/warm_starts/run_92962f0a'
source_path=source_dir/'validated_start_n2.json'
source=json.loads(source_path.read_text())
output=repo/'3_MILP_Serra/2.3_Outputs_and_Results/square_experiments/si/geometry_audits'/f'run_{uuid.uuid4().hex[:8]}'
output.mkdir(parents=True)
rows=[]
flights=pd.read_csv(base.parent/'2.1.1_Input_Data/entry_exit_points.csv').iloc[:2]
for mode in ['cold','positions_only','arrival_flags_only','star_choices_only','arrival_and_star','full','monotone_cold']:
    model,result,ctx=si.build_model(flights,shape='square',return_context=True)
    model.Params.LogToConsole=0
    model.Params.LogFile=str(output/f'{mode}.log')
    model.Params.TimeLimit=8
    model.Params.Threads=4
    model.Params.Seed=0
    model.update()
    xyz=result[3:]
    positions,flags=shared_variables(xyz,ctx['ends'],ctx['fixes'])
    if mode not in ['cold','monotone_cold']:
        metadata=dict(formulation='si-unit-vector-v1',units='metres_seconds',flight_ids=result[0].acId.tolist(),entry_indices=ctx['entry_indices'],steps=result[2],dt=si.DT,horizontal=si.SEP_HOR_M,vertical=si.SEP_VERT_M,shape='square',weather=False,projection_origin=[si.DTW_LAT0,si.DTW_LON0],entry_positions=[[axis[i][ctx['entry_indices'][i]].LB for axis in xyz] for i in range(len(flights))])
        apply_start(model,source_path,metadata,xyz,ctx['ends'],ctx['fixes'])
        for var in positions+flags:
            if mode=='positions_only': keep=var.VarName.startswith('f') and '_m[' in var.VarName
            elif mode=='arrival_flags_only': keep=var.VarName.startswith('is_end_')
            elif mode=='star_choices_only': keep=var.VarName.startswith('fix_')
            elif mode=='arrival_and_star': keep=var.VarName.startswith(('is_end_','fix_'))
            else: keep=True
            if not keep: var.Start=GRB.UNDEFINED
    if mode=='monotone_cold':
        for ends in ctx['ends']:
            for k in range(1,len(ends)):
                model.addConstr(ends[k]>=ends[k-1])
    model.optimize()
    row=dict(mode=mode,status=model.Status,runtime=model.Runtime,solutions=model.SolCount,bound=model.ObjBound if math.isfinite(model.ObjBound) else None,nodes=model.NodeCount)
    if model.SolCount:
        data=np.array([[[axis[i][k].X for axis in xyz] for k in range(result[2])] for i in range(len(flights))])
        ends=np.array([[flight[k].X for k in range(len(flight))] for flight in ctx['ends']])
        checked=validate(data,ends,ctx['entry_indices'],si.SEP_HOR_M,si.SEP_VERT_M)
        row.update(objective=model.ObjVal,gap=model.MIPGap,validation=checked,quality=model.ConstrVio)
    rows.append(row)
    (output/'start_ablation.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps({k:v for k,v in row.items() if k!='validation'}),flush=True)
    model.dispose()

# Isolate the distinction between a Euclidean capsule with square endcaps
# and the swept axis-aligned square, using an interior point far from caps.
with Model() as model:
    model.Params.OutputFlag=0
    model.Params.NonConvex=2
    dx=model.addVar(lb=1000,ub=1000)
    dy=model.addVar(lb=1000,ub=1000)
    enabled=model.addVar(vtype=GRB.BINARY,lb=1,ub=1)
    geometry=build_segment(model,dx,dy,1500,'square_probe')
    point=(380.,620.)
    add_capsule(model,geometry,(0.,0.),(1000.,1000.),point,si.SEP_HOR_M,enabled,'square_probe','square')
    model.optimize()
    # Embed in 3D for the swept-square segment-vs-point check.
    margin,alpha=active_corner_minimum([380,620,0],[-620,-380,0],si.SEP_HOR_M,si.SEP_VERT_M)
    geometry_probe=dict(near=[0,0],far=[1000,1000],point=list(point),horizontal=si.SEP_HOR_M,capsule_status=model.Status,capsule_accepts=model.SolCount>0,swept_square_normalized_clearance=margin,alpha=alpha,euclidean_distance=240/(2**.5))
(output/'geometry_probe.json').write_text(json.dumps(geometry_probe,indent=2))
(output/'source.json').write_text(json.dumps(dict(original_run=str(source_dir),budget_seconds=8,seed=0,threads=4),indent=2))
print('OUTPUT='+str(output),flush=True)
print(json.dumps(geometry_probe),flush=True)
