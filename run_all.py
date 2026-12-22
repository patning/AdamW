"""Regenerate the five included manuscript figures without changing source files."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['all', 'example', 'tabular', 'neural', 'language'],
                        default='all', help='Select an experiment (default: all five figures).')
    parser.add_argument('--output', type=Path, default=ROOT / 'output',
                        help='Destination for figures, working files, logs, and run report.')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    # Keep copied working files outside the source subdirectories.
    for source in [ROOT / 'example', ROOT / 'practical']:
        if output == source or source in output.parents:
            parser.error('--output must be outside the example/ and practical/ source directories')
    work = output / 'work'
    figures = output / 'figures'
    logs = output / 'logs'
    for folder in [work, figures, logs]:
        folder.mkdir(parents=True, exist_ok=True)
    for name in ['example', 'practical']:
        shutil.copytree(ROOT / name, work / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    env['MPLCONFIGDIR'] = str(output / 'matplotlib-cache')
    env['PYTHONHASHSEED'] = '0'
    records = []

    def run(label, command):
        print(f'Running {label} ...', flush=True)
        start = time.monotonic()
        logfile = logs / (label + '.txt')
        with logfile.open('w') as handle:
            proc = subprocess.run([sys.executable, *command], cwd=work, env=env,
                                  stdout=handle, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{label} failed; see {logfile}')
        records.append({'task': label, 'seconds': round(time.monotonic() - start, 2)})

    def script(label, relative):
        run(label, [str(work / relative)])

    def render(name):
        # Import the original renderer without triggering unrelated experiments.
        run('plot_' + name, ['-c',
            "import runpy,sys; ns=runpy.run_path(sys.argv[1]); ns[sys.argv[2]]()",
            str(work / 'practical/paper_figures/make_paper_figures.py'), name])

    outputs = {}
    if args.only in ['all', 'example']:
        script('example_well', 'example/data/well/simulate_well.py')
        script('example_moment', 'example/data/moment/simulate_moment.py')
        script('example_plot', 'example/make_figure.py')
        outputs['AdamW_example.png'] = 'example/AdamW_example.png'
    if args.only in ['all', 'tabular']:
        script('tabular', 'practical/tabular/run_tabular.py')
        render('tabular')
        outputs['adamw_tabular_schedule.pdf'] = 'practical/paper_figures/tabular_schedule.pdf'
    if args.only in ['all', 'neural']:
        script('neural_outlier', 'practical/neural/run_neural.py')
        script('neural_stationary', 'practical/neural/run_stationary_noise.py')
        render('neural')
        outputs['adamw_neural_stationary_noise.pdf'] = 'practical/paper_figures/neural_stationary_noise.pdf'
        outputs['adamw_neural_outlier_response.pdf'] = 'practical/neural/neural_outlier_response.pdf'
    if args.only in ['all', 'language']:
        script('language', 'practical/language_model/run_experiment.py')
        render('language_model')
        outputs['adamw_language_model_sampling_bias.pdf'] = 'practical/paper_figures/language_model_sampling_bias.pdf'
    hashes = {}
    for name, relative in outputs.items():
        source = work / relative
        if not source.is_file():
            raise FileNotFoundError(f'Expected figure was not generated: {source}')
        shutil.copy2(source, figures / name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    from importlib.metadata import version
    report = {'python': sys.version, 'platform': platform.platform(),
              'numpy': version('numpy'), 'scipy': version('scipy'),
              'matplotlib': version('matplotlib'), 'selection': args.only,
              'tasks': records, 'figure_sha256': hashes}
    (output / ('run_report_' + args.only + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(f'Created {len(outputs)} figures in {figures}', flush=True)


if __name__ == '__main__':
    main()
