import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["pzt-block"]:
        from .pzt_block import main

        raise SystemExit(main(sys.argv[2:]))

    from .cli import main

    raise SystemExit(main())
