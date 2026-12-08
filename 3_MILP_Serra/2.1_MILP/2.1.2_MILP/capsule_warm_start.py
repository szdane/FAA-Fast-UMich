"""Transfer shared trajectory/arrival/STAR variables between the two models."""
import json
import math
from pathlib import Path
import tempfile


def shared_variables(axes, ends, fixes):
    positions = [v for axis in axes for flight in axis for v in flight.values()]
    flags = [flight[k] for flight in ends for k in range(len(flight))]
    choices = [v for flight in fixes for v in flight.values()]
    return positions, flags + choices


def save_start(path, metadata, axes, ends, fixes, validation):
    if not validation or not validation['passed']:
        raise ValueError('Export requires a trajectory that passed interval validation')
    positions, discrete = shared_variables(axes, ends, fixes)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted generation must never leave a partial cached start.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(dict(metadata=metadata, validation=validation,
                           variables={v.VarName: v.X for v in positions + discrete}), stream, indent=2)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def apply_start(model, path, metadata, axes, ends, fixes, fixed_trajectory=False):
    source = json.loads(Path(path).read_text())
    if source['metadata'] != metadata:
        raise ValueError('Warm-start flight IDs, time grid, units, thresholds or weather do not match this model')
    if not source.get('validation', {}).get('passed'):
        raise ValueError('Warm-start source did not pass interval validation')
    positions, discrete = shared_variables(axes, ends, fixes)
    expected = {v.VarName for v in positions + discrete}
    if set(source['variables']) != expected:
        raise ValueError('Warm-start shared variable names do not match this model')
    for var in positions + discrete:
        value = float(source['variables'][var.VarName])
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite warm-start value for {var.VarName}')
        # Binary values are rounded within the usual integrality tolerance.
        # Continuous positions retain their original precision.
        if var.VType == 'B':
            if abs(value - round(value)) > 1e-5:
                raise ValueError(f'Nonintegral warm-start flag {var.VarName}')
            value = round(value)
        var.Start = value
    if fixed_trajectory:
        # Leave arrival flags and fix choices free, so infeasibility concerns
        # this trajectory rather than one particular bookkeeping assignment.
        for var in positions:
            model.addConstr(var == source['variables'][var.VarName], name=f'fixed_start_{var.VarName}')
        model.setObjective(0)
    return dict(source=str(Path(path).resolve()), shared_variables=len(expected),
                fixed_positions=len(positions) if fixed_trajectory else 0,
                auxiliary_variables='Unspecified; Gurobi must complete the partial start')
