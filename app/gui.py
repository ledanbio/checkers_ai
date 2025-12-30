"""
Thin re-export module.

The full Tkinter GUI implementation lives in `app/gui_app.py`.
`main.py` imports `CheckersGUI` from here to keep the entrypoint stable while we refactor.
"""

from app.gui_app import CheckersGUI

__all__ = ["CheckersGUI"]


