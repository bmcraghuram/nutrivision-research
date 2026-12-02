"""Development entry point: nutrivision doctor | nutrivision serve."""
import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def doctor():
    packages = {}
    for name in ('fastapi', 'uvicorn', 'numpy', 'Pillow', 'tensorflow', 'tensorflow-cpu', 'torch', 'torchvision'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    run = Path(os.getenv('NUTRIVISION_RUN', 'runs/historical_seed42')).resolve()
    web = Path(__file__).parent / 'web'
    print(json.dumps({'packages': packages, 'run_directory': str(run),
                      'model_file_present': (run / 'model.keras').is_file() or (run / 'model.pt').is_file(),
                      'calibration_file_present': (run / 'calibration.json').is_file() or (run / 'deployment.json').is_file(),
                      'web_assets_present': all((web / name).is_file() for name in ('index.html', 'app.js', 'style.css')),
                      'nutrition_contact_configured': bool(os.getenv('OFF_USER_AGENT'))}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('doctor', help='Report dependencies, assets, and model artifact availability')
    serve = commands.add_parser('serve', help='Start the local development application')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8000)
    serve.add_argument('--reload', action='store_true')
    commands.add_parser('evaluate', help='Evaluate the application pipeline; use nutrivision evaluate --help')
    if len(sys.argv) > 1 and sys.argv[1] == 'evaluate':
        from .evaluate import main as evaluate_main
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        return evaluate_main()
    args = parser.parse_args()
    if args.command == 'doctor':
        doctor()
    else:
        import uvicorn
        uvicorn.run('nutrivision.api:app', host=args.host, port=args.port, reload=args.reload)


if __name__ == '__main__':
    main()
