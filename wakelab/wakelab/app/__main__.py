"""The wakelab window. Starts paused, --run starts it going."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from wakelab.app.window import MainWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wakelab-app", description=__doc__)
    parser.add_argument("--run", action="store_true", help="start solving immediately")
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    app = QApplication([sys.argv[0], *rest])
    app.setApplicationName("wakelab")
    window = MainWindow()
    window.show()
    if args.run:
        window.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
