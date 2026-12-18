#!/usr/bin/env python3
"""
Waspinator - A trap controller for catching Vespa velutina (Asian hornets).

This script uses YOLO object detection to identify hornets and triggers
a hardware trap when appropriate conditions are met.
"""

import argparse
from collections import deque
from enum import Enum, auto
import logging

import cv2
from ultralytics.models import YOLO

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================

IMG_SIZE = (640, 640)
HISTORY_LENGTH = 3
VELUTINA = "Vespa_velutina"

# =============================================================================
# Trap State and Commands
# =============================================================================

class TrapState(Enum):
    WAITING_FOR_CLEARANCE = auto()
    READY_TO_TRIGGER = auto()


class TrapCommand(Enum):
    NO_OP = auto()
    TRIGGER = auto()
    RESET = auto()


# =============================================================================
# Trap Implementations
# =============================================================================

class TrapController:
    def __init__(self, trap, initial_state=TrapState.WAITING_FOR_CLEARANCE):
        self.trap = trap
        self.state = initial_state

    def handle_command(self, command: TrapCommand):
        logger.debug("Handling command: %s", command)
        if command == TrapCommand.TRIGGER:
            self.trap.trigger()
        elif command == TrapCommand.RESET:
            self.trap.reset()
        elif command == TrapCommand.NO_OP:
            logger.debug("NO_OP command received; doing nothing.")


class FakeTrap:
    """A fake trap implementation for simulation mode."""

    def trigger(self):
        logger.info("FAKE TRAP TRIGGERED")

    def ready(self) -> bool:
        return True

    def reset(self):
        logger.info("FAKE TRAP RESET")


# =============================================================================
# Decision Logic
# =============================================================================

def decide(
    current_state: TrapState, summary_history: deque[list[dict]], is_trap_ready: bool
) -> tuple[TrapCommand, TrapState]:
    """Decide whether to trigger, reset, or do nothing based on detection history."""

    if not is_trap_ready:
        # Trap is not ready yet; we wait
        return (TrapCommand.NO_OP, current_state)

    if current_state == TrapState.READY_TO_TRIGGER:
        every_summary_has_vespa_velutina = all(
            any(d.get("name") == VELUTINA for d in summary) for summary in summary_history
        )
        anything_else_detected = any(
            any(d.get("name") != VELUTINA for d in frame) for frame in summary_history
        )

        if not anything_else_detected and every_summary_has_vespa_velutina:
            return (TrapCommand.TRIGGER, TrapState.WAITING_FOR_CLEARANCE)
        return (TrapCommand.NO_OP, current_state)

    elif current_state == TrapState.WAITING_FOR_CLEARANCE:
        any_velutina_detected = any(
            any(d.get("name") == VELUTINA for d in summary) for summary in summary_history
        )

        if not any_velutina_detected:
            return (TrapCommand.RESET, TrapState.READY_TO_TRIGGER)
        return (TrapCommand.NO_OP, current_state)

    return (TrapCommand.NO_OP, current_state)


# =============================================================================
# Image Validation
# =============================================================================

def validate_image_size(frame, expected_size, source_path=None):
    """
    Validate that an image has the expected dimensions.
    
    Args:
        frame: Input image (numpy array, HxWxC)
        expected_size: Expected dimension (int), image must be expected_size x expected_size
        source_path: Optional path to the source image file (used in error message)
    
    Raises:
        ValueError: If the image dimensions do not match expected_size x expected_size
    """
    h, w = frame.shape[:2]
    
    if h != expected_size or w != expected_size:
        path_info = f" ({source_path})" if source_path else ""
        raise ValueError(
            f"Image{path_info} has invalid size {w}x{h}, expected {expected_size}x{expected_size}"
        )


# =============================================================================
# Frame Provider
# =============================================================================

class CSVFrameProvider:
    """Frame provider that reads image paths from a CSV file."""

    def __init__(self, csv_path, expected_size):
        import csv

        self.expected_size = expected_size
        self.image_paths = []
        self.pos = 0
        with open(csv_path, newline="") as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                self.image_paths.append(row[0])

    def __iter__(self):
        return self

    def __next__(self):
        if self.pos >= len(self.image_paths):
            raise StopIteration
        path = self.image_paths[self.pos]
        frame = cv2.imread(path)
        if frame is None:
            raise ValueError(f"Failed to open image: {path}")
        validate_image_size(frame, self.expected_size, source_path=path)
        logger.info(path)
        self.pos += 1
        return frame

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


# =============================================================================
# Display
# =============================================================================

class FrameDisplay:
    """Display frames in a window with optional step-through mode."""

    def __init__(self, window_name="Waspinator", width=800, height=600):
        self.window_name = window_name
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, width, height)

    def show_and_check_quit(self, frame, quit_key="q", pause=False, step_key=" "):
        cv2.imshow(self.window_name, frame)
        if pause:
            # Wait until space (or quit) is pressed
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord(step_key):
                    return False  # don't quit, advance to next frame
                if key == ord(quit_key):
                    return True  # quit
        else:
            key = cv2.waitKey(1) & 0xFF
            return key == ord(quit_key)

    def close(self):
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# =============================================================================
# Main Entry Point
# =============================================================================

def main(model=None, argv=None):
    if model is None:
        model = YOLO("./models/yolo26s-waspinator-chamber.pt", task="detect")

    parser = argparse.ArgumentParser(description="Catch some vespa velutinas.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    start_parser = subparsers.add_parser("start", help="Start the waspinator trap")
    start_parser.add_argument(
        "-s",
        "--source",
        required=True,
        help="Path to CSV file containing image paths",
    )
    start_parser.add_argument("--show", action="store_true", help="Enable frame display")
    start_parser.add_argument(
        "--step", action="store_true", help="Pause after each frame; press space to continue"
    )
    start_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"],
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level)

    if args.command == "start":
        trap = FakeTrap()
        trap_controller = TrapController(trap)
        display = FrameDisplay() if args.show else None

        summary_history = deque([], maxlen=HISTORY_LENGTH)
        current_state = TrapState.READY_TO_TRIGGER

        with CSVFrameProvider(args.source, expected_size=IMG_SIZE[0]) as frame_provider:
            for frame in frame_provider:
                result = model(frame)[0]
                summary_history.append(result.summary())

                command, next_state = decide(current_state, summary_history, trap.ready())

                trap_controller.handle_command(command)
                current_state = next_state

                if display:
                    if display.show_and_check_quit(result.plot(), pause=args.step):
                        break

        if display:
            display.close()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
