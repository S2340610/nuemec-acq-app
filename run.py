"""Entry point for Nuemec Acquisition (also used by PyInstaller)."""
import multiprocessing

if __name__ == '__main__':
    # v0.9.16: the map detectors compute in worker processes started with spawn. In the built app each worker
    # starts this program again; freeze_support() runs it as a worker and stops here, before Qt is imported.
    multiprocessing.freeze_support()
    from nuemec_acq.app import main
    main()
