"""Entry point for the automatically managed USB shared-memory service."""

import argparse
import json

from .ipc import SharedCameraService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    SharedCameraService(json.loads(args.config), key=args.key).run()


if __name__ == '__main__':
    main()
