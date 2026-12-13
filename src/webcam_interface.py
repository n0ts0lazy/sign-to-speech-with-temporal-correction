"""Compatibility entry point for the native V1 webcam preview."""

if __package__:  # Package import
    from .webcam_handler_host import run_webcam
else:  # Direct execution: python webcam_interface.py
    from webcam_handler_host import run_webcam


if __name__ == "__main__":
    run_webcam()
