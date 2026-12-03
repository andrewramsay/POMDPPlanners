# Testing with the debug viewer

## Tiger problem

This is the only supported environment at the moment. 

Run `uv sync --group viewer` to create a venv including the optional tree viewer dependency.

Then run `uv run scripts/tree_viewer_pft_dpw_tiger.py`, and open a browser at `http://localhost:8766`.

The script should:
 - wait for a browser to connect
 - run a few steps of the environment
 - pause after each one to show the full tree in the viewer (click `Continue` in the viewer to move onto the next step)

This example doesn't yet have any events that trigger during a single simulation, it only pauses at the end of a set of simulations. 
