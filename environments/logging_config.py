import logging

from tqdm import tqdm


class TqdmLoggingHandler(logging.Handler):
    """Write log records through tqdm.write so they appear above active progress bars instead of breaking them."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def configure_logging(level=logging.INFO):
    handler = TqdmLoggingHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # Third-party libraries are noisy at DEBUG; keep our own modules verbose only.
    for noisy in ("matplotlib", "PIL", "h5py", "tensorboard", "urllib3"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))
