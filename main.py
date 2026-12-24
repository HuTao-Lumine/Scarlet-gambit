"""Entry point for Silver Palace - Scarlet Gambit Overlay Deck Tracker."""

import argparse
import os
import sys


def _check_dependencies() -> None:
    """Verify required third-party packages are installed and print a helpful hint if not."""
    required = [
        ("cv2", "opencv-python-headless"),
        ("numpy", "numpy"),
        ("mss", "mss"),
    ]
    missing = []
    for mod_name, pkg_name in required:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        print(f"[ERROR] Missing required packages: {', '.join(missing)}")
        print("Install all dependencies with:")
        print("    pip install -r requirements.txt")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Silver Palace - Scarlet Gambit Deck Tracker & Hand Calculator"
    )
    parser.add_argument(
        "--test-image",
        type=str,
        default=None,
        help="Optional path to a 16:9 screenshot PNG to test/preview without running the game.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.15,
        help="Auto-scan interval in seconds (default: 0.15).",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable EasyOCR HUD & Hand Level-Up reading for lower memory/CPU usage.",
    )
    parser.add_argument(
        "--rebuild-templates",
        action="store_true",
        help="Force re-extracting rank/suit templates from reference screenshots.",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=None,
        help="Directory of 1920x1080 reference screenshots used with --rebuild-templates.",
    )
    args = parser.parse_args()

    _check_dependencies()

    from src.extract_templates import extract_templates
    from src.overlay import ScarletGambitOverlay

    base_dir = os.path.dirname(os.path.abspath(__file__))
    templates_dir = os.path.join(base_dir, "templates")
    meta_path = os.path.join(templates_dir, "meta.json")

    if args.rebuild_templates:
        source_dir = args.source_dir or os.path.join(base_dir, "reference_screenshots")
        if not os.path.isdir(source_dir):
            print(f"[ERROR] Reference screenshots directory not found: {source_dir}")
            print("Provide one via --source-dir <path> when using --rebuild-templates.")
            sys.exit(1)
        print(f"Building rank & suit templates from {source_dir}...")
        extract_templates(source_dir, templates_dir)
    elif not os.path.exists(meta_path):
        print(f"[ERROR] Pre-built templates not found at {meta_path}.")
        print("Ensure the `templates/` directory from the repository is intact.")
        sys.exit(1)

    app = ScarletGambitOverlay(
        templates_dir=templates_dir,
        scan_interval=args.interval,
        test_image_path=args.test_image,
        enable_ocr=not args.no_ocr,
    )
    app.run()


if __name__ == "__main__":
    main()
