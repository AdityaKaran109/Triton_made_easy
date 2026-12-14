"""Allow invoking the CLI via `python -m triton_easy`."""

from triton_easy.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
