"""
This script runs the POMDPPlanners "Tiger" problem with the PFT_DPW planner, but shows the
finished tree after each step. Currently this implementation doesn't support interactive
viewing so you can't e.g. step through the creation of the tree, it's just meant to test
the "adapter" class used to translate from the POMDPPlanners tree/node representations
to those used by the viewer.

To try it out:

    # create a venv and include the viewer as a dependency
    uv sync --group viewer

    # run the script with the viewer running in a background thread
    uv run scripts/tree_viewer_pft_dpw_tiger.py

The script waits for a browser to connect before running any simulations. After each
complete tree is created it will update the viewer and pause until the "Continue" button
is clicked.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
from tree_viewer import KV, ViewerServer, fmt
from tree_viewer.http import serve_viewer_in_background

from POMDPPlanners.environments.tiger_pomdp import TigerPOMDP
from POMDPPlanners.environments.tiger_pomdp.tiger_pomdp import STATES
from POMDPPlanners.planners.mcts_planners.pft_dpw import PFT_DPW
from POMDPPlanners.utils.action_samplers import DiscreteActionSampler
from POMDPPlanners.utils.belief_factory import create_environment_belief
from POMDPPlanners.utils.visualization.tree_viewer_adapter import (
    TreeViewerAdapter,
    make_session,
)

logger = logging.getLogger(__name__)


def tiger_belief_label(belief: Any) -> str:
    """
    Generates a label for belief/observation nodes showing tiger_left belief value.
    """
    dist = belief.to_unique_support_distribution()
    p_left = float(dist.probability(["tiger_left"])[0])
    return f"L={p_left:.2f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--steps", type=int, default=5, help="episode length")
    parser.add_argument("--sims", type=int, default=200, help="simulations per step")
    parser.add_argument("--depth", type=int, default=5, help="planning depth")
    parser.add_argument("--particles", type=int, default=100, help="belief particles")
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="localhost")
    parser.add_argument(
        "--ws-port", type=int, default=8765, help="viewer websocket port"
    )
    parser.add_argument("--http-port", type=int, default=8766, help="viewer page port")
    parser.add_argument(
        "--no-http",
        action="store_true",
        help="don't serve the viewer page (e.g. if `tree-viewer serve` is already running)",
    )
    return parser.parse_args()


def run_steps(server: ViewerServer, args: argparse.Namespace) -> None:
    """
    Run <arg.steps> steps of the Tiger POMDP environment.
    """

    np.random.seed(args.seed)

    # create the POMDPPlanners objects following the README's pattern
    env = TigerPOMDP(discount_factor=args.discount)
    planner = PFT_DPW(
        environment=env,
        discount_factor=args.discount,
        depth=args.depth,
        name="PFT_DPW",
        action_sampler=DiscreteActionSampler(env.get_actions()),
        n_simulations=args.sims,
    )
    belief = create_environment_belief(env, n_particles=args.particles)

    # states are tiger_left and tiger_right
    state = STATES[np.random.randint(len(STATES))]

    total_reward = 0.0

    # initialize the debug viewer session for this configuration
    server.begin_session(
        make_session(
            "PFT_DPW on Tiger",
            subtitle=f"{args.steps} steps, {args.sims} simulations per step",
        )
    )

    for step in range(1, args.steps + 1):
        # here the README pattern would simply be:
        #   actions, _ = planner.action(belief)
        #
        # however this ends up calling the `action` method in the module
        # planners.planners_utils.path_simulations_policy_arena, and that method builds
        # the tree as a local variable and discards it when the action is returned, it
        # isn't kept around for reference afterwards.
        #
        # what the method basically does is:
        #   - check for terminal belief state and return random action if so (Tiger has no terminal state)
        #   - call _learn_tree() to build the tree
        #   - collect some metrics we don't care about here
        #   - select an action by calling _select_final_action
        #
        # so the loop body here does that locally instead of calling action(), so we can
        # access the newly created tree, skipping the metrics step
        tree, root_id = planner._learn_tree(belief)  # pyrefly: ignore[protected-access]
        action = planner._select_final_action(tree, root_id)  # pyrefly: ignore[protected-access]

        next_state = env.sample_next_state(state, action)
        observation = env.sample_observation(next_state, action)
        reward = env.reward(state, action, next_state)
        total_reward += reward

        # create the object used to convert the POMDPPlanners tree into the structure
        # the viewer understands
        adapter = TreeViewerAdapter(
            tree, root_id, belief_label=tiger_belief_label, true_state=state
        )

        # tell the server/viewer there's a new tree ready
        title = f"Step {step} / {args.steps}"
        server.begin_tree(title, node_info=adapter.node_info)

        # this configures the content of the key/value rows shown in the viewer's sidebar
        step_rows = [
            ("Step", title),
            ("True state", str(state)),
            ("Chosen action", str(action)),
            ("Observation", str(observation)),
            ("Reward", fmt(reward, 1)),
            ("Total reward", fmt(total_reward, 1)),
        ]

        # generate an event from the adapter carrying the new tree and related info. the
        # adapter configures this event to be non-skippable so the viewer always pauses
        # when it is received
        server.emit(
            adapter.tree_ready_event(
                f"{title}: {len(tree)} nodes, state={state} action={action} "
                f"observation={observation} reward={fmt(reward, 1)}"
            ),
            tree=adapter.tree_view,
            blocks=lambda rows=step_rows, a=adapter: [
                KV(rows=rows),
                *a.summary_blocks(),
            ],
        )

        belief = belief.update(action=action, observation=observation, pomdp=env)
        state = next_state

    # leave the viewer in a state where the last tree can still be interacted with
    server.set_idle(f"Episode finished, total reward {fmt(total_reward, 1)}")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    # start the debug viewer in a background thread (unless it's already running separately, as indicated
    # by being passed --no-http)
    httpd = None
    if not args.no_http:
        httpd = serve_viewer_in_background(
            args.host, args.http_port, args.host, args.ws_port
        )
        logger.info("open http://%s:%d in a browser", args.host, args.http_port)

    # create the server and connect to the viewer
    server = ViewerServer(args.host, args.ws_port)
    server.start()
    try:
        # pause here until the browser reports a client has connected
        server.wait_for_client(timeout=300)

        #
        run_steps(server, args)
        logger.info("episode finished, Ctrl-C to exit")
        while True:
            input()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        server.stop()
        if httpd is not None:
            httpd.shutdown()


if __name__ == "__main__":
    main()
