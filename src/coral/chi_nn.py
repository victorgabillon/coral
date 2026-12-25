"""Module for the ChiNN class."""

import sys
import traceback
from pathlib import Path
from zipfile import is_zipfile

import torch
from torch import nn

from coral.utils.logger import coral_logger
from coral.utils.small_tools import MyPath, resolve_package_path


class ChiNN(nn.Module):
    """The Generic Neural network class of chipiron."""

    def init_weights(self) -> None:
        """Initialize the weights of the model."""
        raise NotImplementedError("not implemented in base class")

    def load_weights_from_file(self, path_to_param_file: MyPath) -> None:
        """Load a modern ZIP state dictionary with safe, strict deserialization.

        Args:
            path_to_param_file (MyPath): The path to the parameter file.

        """
        coral_logger.info("load_or_init_weights from %s", path_to_param_file)
        try:  # load
            resolved_path = resolve_package_path(str(path_to_param_file))
            coral_logger.info("loading the existing param file %s", resolved_path)
            with Path(resolved_path).open("rb") as stream:
                if not is_zipfile(stream):
                    msg = "Expected a modern ZIP state_dict checkpoint; legacy files are unsupported"
                    raise ValueError(msg)
                stream.seek(0)
                self.load_state_dict(
                    torch.load(
                        stream,
                        weights_only=True,
                        map_location=None if torch.cuda.is_available() else "cpu",
                    ),
                    strict=True,
                )

        except OSError:  # init
            # Print the full traceback to stderr
            traceback.print_exc()

            resolved_path = resolve_package_path(str(path_to_param_file))
            coral_logger.error("no file %s at %s", path_to_param_file, resolved_path)
            sys.exit(
                f"Error: no NN weights file and no rights to create it for file {path_to_param_file}"
            )

    def log_readable_model_weights_to_file(self, file_path: str) -> None:
        """Log the model weights to a file in a human-readable format.

        Args:
            file_path (str): The path to the file where the weights will be logged.

        Raises:
            Exception: If the logging fails.

        """
        raise NotImplementedError("not implemented in base class")
