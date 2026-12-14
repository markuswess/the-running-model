import sys

from ngapp.cli.serve_standalone import main as startup


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "fit":
        from .cli import main as fit_main

        return fit_main(argv[1:])
    startup(app_module="the_running_model.appconfig")


if __name__ == "__main__":
    main()
