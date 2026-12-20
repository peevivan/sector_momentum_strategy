# Makes pytest find the project folder, and draws charts without opening windows.
import os
os.environ.setdefault("MPLBACKEND", "Agg")
