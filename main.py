"""
Entrypoint: launch the Checkers GUI.

All UI logic lives in `app/gui_app.py` (extracted from the previous monolithic main.py).
"""

import tkinter as tk

from app.gui import CheckersGUI


def main() -> None:
    root = tk.Tk()
    CheckersGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()


