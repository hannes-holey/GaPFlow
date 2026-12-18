import time
from pathlib import Path

import yaml

from GaPFlow.problem import Problem


CONFIG_DIR = Path('../../config_lib/validation')


def load_template(name):
    with open(CONFIG_DIR / f'{name}.yaml', 'r') as f:
        return f.read()


def apply_overrides(config, overrides):
    """Set keys in a nested config dict by full dotted path, e.g.
    'numerics.dt' or 'implicit_solver.stabilization.oss'. Missing sections
    and keys along the path are created.
    """
    for key, value in overrides.items():
        *parents, leaf = key.split('.')
        node = config
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = value
    return config


def build_config(template, solver, **overrides):
    config = yaml.safe_load(template)
    apply_overrides(config, {'numerics.solver': solver, **overrides})
    return yaml.safe_dump(config)


def run_solver(template, solver, **overrides):
    yaml_str = build_config(template, solver, **overrides)
    problem = Problem.from_string(yaml_str)
    t0 = time.perf_counter()
    problem.run()
    elapsed = time.perf_counter() - t0
    if solver == 'explicit':
        X = problem.topo.xx[1:-1, 1] / problem.grid['Lx']
        rho = problem.q[0][1:-1, 1].copy()
        jx = problem.q[1][1:-1, 1].copy()
    else:
        fields = problem.fem_solver.fields
        X = fields.get_field('x_norm')[:, 0]
        rho = fields.get_field('rho')[:, 0]
        jx = fields.get_field('jx', grid='Q1')[:, 0]
    return X, rho, jx, elapsed


def run_pressure_profile(template, **overrides):
    yaml_str = build_config(template, 'implicit', **overrides)
    problem = Problem.from_string(yaml_str)
    problem.run()
    fields = problem.fem_solver.fields
    return fields.get_field('x_norm')[:, 0], fields.get_field('p').mean(axis=1)


def run_all_solvers(template, explicit_overrides=None, skip=None, **common_overrides):
    explicit_overrides = explicit_overrides or {}
    results = {}
    for solver in ['explicit', 'implicit']:
        if skip and solver in skip:
            continue
        overrides = {**common_overrides, **(explicit_overrides if solver == 'explicit' else {})}
        X, rho, jx, elapsed = run_solver(template, solver, **overrides)
        results[solver] = {'X': X, 'rho': rho, 'jx': jx, 'time': elapsed}
    return results


def print_timing(results):
    print("Timing:")
    for name, res in results.items():
        print(f"  {name:<10} {res['time']:>6.2f} s")


def run_reynolds_solver(template, reynolds, topo_fn=None, **overrides):
    overrides = {'implicit_solver.equations.reynolds': reynolds, **overrides}
    problem = Problem.from_string(build_config(template, 'implicit', **overrides))
    if topo_fn is not None:
        topo_fn(problem)
    t0 = time.perf_counter()
    problem.run()
    elapsed = time.perf_counter() - t0

    fields = problem.fem_solver.fields
    rho_eff = fields.get_field('rho')
    if 'theta' in problem.fem_solver.variables:
        rho_eff *= 1 - fields.get_field('theta')
    return {'x': fields.get_field('x_physical'), 'y': fields.get_field('y_physical'), 'p': fields.get_field('p'),
            'rho_eff': rho_eff, 'Lx': problem.grid['Lx'], 'Ly': problem.grid['Ly'], 'time': elapsed}


def run_reynolds_comparison(template, topo_fn=None, **common_overrides):
    return {name: run_reynolds_solver(template, name == 'reynolds', topo_fn=topo_fn, **common_overrides)
            for name in ['ns', 'reynolds']}
