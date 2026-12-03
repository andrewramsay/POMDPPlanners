"""
This module deals with mapping the "arena" trees POMDPPlanners uses to tree_viewer.TreeView,
along with other related debug server/viewer functionality (starting a session, defining events,
implementing a "get node information" callback etc).

The basic usage is:

    # tell the server to create a new session
    server.begin_session(make_session("Tiger + PFT_DPW"))
    # build the tree (using _learn_tree allows us to retain a reference to the tree)
    tree, root_id = planner._learn_tree(belief)
    # wrap the tree in the adapter class
    adapter = TreeViewerAdapter(tree, root_id, true_state=state)
    # tell the server a new tree is ready and supply the .node_info callback
    server.begin_tree("Step 1", node_info=adapter.node_info)
    # send the "tree ready" event so the viewer loads the tree via adapter.tree_view and pauses
    # to display it
    server.emit(adapter.tree_ready_event("Step 1"), tree=adapter.tree_view)
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from tree_viewer import (
    KV,
    BarChart,
    Block,
    Chart,
    Event,
    EventSpec,
    LegendEntry,
    NodeInfo,
    NodeStyle,
    NodeView,
    Session,
    Table,
    Text,
    TreeView,
    fmt,
)

from POMDPPlanners.core.tree.arena import ACTION, Tree

# currently this implementation doesn't support interactively stepping through the tree
# with per-simulation events; all it defines is a single "TREE_READY" event that is emitted
# after the full tree has been constructed. it sets skippable=False so the viewer always
# pauses at that point
TREE_READY = "TREE_READY"
EVENTS = (EventSpec(id=TREE_READY, label="Tree ready", skippable=False),)

# styling for the different types of node
STYLES = {
    "root": NodeStyle(shape="circle", fill="#379637", text="#ffffff"),
    "belief": NodeStyle(shape="circle", fill="#379637", text="#ffffff"),
    # a belief node that hasn't been simulated from yet (only expanded, then rolled out)
    "belief_unvisited": NodeStyle(shape="circle", fill="#a8d5a8", text="#000000"),
    "action": NodeStyle(shape="square", fill="#373796", text="#ffffff"),
    # the root action the planner would choose (highest Q)
    "action_best": NodeStyle(shape="square", fill="#e94560", text="#ffffff"),
}

# viewer legend entries, linked to the styles above
LEGEND = (
    LegendEntry(style="belief", label="Belief node"),
    LegendEntry(style="belief_unvisited", label="Unvisited belief node"),
    LegendEntry(style="action", label="Action node"),
    LegendEntry(style="action_best", label="Chosen action"),
)

MAX_LABEL_LEN = 12
BELIEF_COLOR = "#1f77b4"
TRUE_STATE_COLOR = "#e94560"


def make_session(title: str, subtitle: str | None = None) -> Session:
    """
    Create and return a Session object for the debug server.
    """
    return Session(
        title=title, subtitle=subtitle, events=EVENTS, styles=STYLES, legend=LEGEND
    )


def short_repr(text: str, max_len: int = MAX_LABEL_LEN) -> str:
    """
    Given a string representing some value, truncate if necessary and return it
    """
    return text if len(text) <= max_len else text[: max_len - 1] + "..."


def _same(a: Any, b: Any) -> bool:
    """
    Test for equality including numpy arrays
    """
    try:
        return bool(np.array_equal(a, b)) if isinstance(a, np.ndarray) else bool(a == b)
    except (TypeError, ValueError):
        return False


def belief_charts(
    belief: Any, true_state: Any = None
) -> tuple[list[Chart], list[Block]]:
    """
    Create simple belief chart using the tree's current belief state.

    For the Tiger problem there are only two states to show here (left/right).
    """
    # based on quickstart docs
    belief_distribution = belief.to_unique_support_distribution()

    values = list(belief_distribution.values)
    probs = [float(p) for p in belief_distribution.probs]

    # sort using the state labels so the ordering stays consistent
    order = sorted(range(len(values)), key=lambda i: str(values[i]))

    categories = [short_repr(values[i], 20) for i in order]
    bar_values = [probs[i] for i in order]

    highlight = [n for n, i in enumerate(order) if _same(values[i], true_state)]
    chart = BarChart(
        id="belief",
        title="Belief",
        categories=categories,
        values=bar_values,
        y_label="P(state)",
        y_domain=(0.0, 1.0),
        colors=[BELIEF_COLOR] * len(categories),
        highlight=highlight,
        value_labels=[fmt(v, 3) for v in bar_values],
    )

    blocks: list[Block] = []
    if true_state is not None:
        blocks.append(
            Text(text=f"Highlighted: true state {short_repr(true_state, 40)}")
        )

    return [chart], blocks


class TreeViewerAdapter:
    """
    A class that translates a POMDPPlanners search tree into the tree_viewer equivalent.

    Args:
        <tree>: the arena tree, e.g. from ``planner._learn_tree(belief)``
        <root_id>: id of the root belief node
        <format_action>: callable to generate a label for an action node
        <format_observation>: callable to generate a label for a belief node that has an observation
        <belief_label>: label for a belief node without an observation (default "B")
        <true_state>: the environment's actual state at the root node, highlighted in belief charts
    """

    def __init__(
        self,
        tree: Tree,
        root_id: int,
        *,
        format_action: Callable[[Any], str] = short_repr,
        format_observation: Callable[[Any], str] = short_repr,
        belief_label: Callable[[Any], str] | None = None,
        true_state: Any = None,
    ) -> None:
        self.tree = tree
        self.root_id = root_id
        self.format_action = format_action
        self.format_observation = format_observation
        self.belief_label = belief_label
        self.true_state = true_state
        children = tree.children_ids[root_id]
        self.best_action_id: int | None = (
            max(children, key=lambda cid: tree.q_value[cid])
            if len(children) > 0
            else None
        )

    def _node_ids(self) -> range:
        """
        Returns the number of nodes that actually exist in the tree.

        The "arena" tree structure (core.tree.arena) uses a structure with set of columns per node attribute,
        so each node is represented by applying the same index across all columns. So the node IDs are
        always represented by the number of rows that the set of columns have.
        """
        return range(len(self.tree))

    def _style(self, node_id: int) -> str:
        """
        Return the appropriate style label for a given node ID.
        """
        if node_id == self.root_id:
            return "root"

        if self.tree.kind[node_id] == ACTION:
            return "action_best" if node_id == self.best_action_id else "action"

        return "belief" if self.tree.visit_count[node_id] > 0 else "belief_unvisited"

    def _label(self, node_id: int) -> str:
        """
        Return a label string for a given node ID.
        """
        tree = self.tree
        if node_id == self.root_id:
            return "R"

        if tree.kind[node_id] == ACTION:
            return self.format_action(tree.action[node_id])

        if tree.observation[node_id] is not None:
            return self.format_observation(tree.observation[node_id])

        if self.belief_label is not None:
            return self.belief_label(tree.belief[node_id])

        return "B"

    def _value(self, node_id: int) -> tuple[str, float | None]:
        """
        Return a (label, value) representation for a given node ID.

        ("Q", q) for action nodes, ("V", v) for belief nodes; None if never visited.
        """
        tree = self.tree
        visited = tree.visit_count[node_id] > 0
        if tree.kind[node_id] == ACTION:
            return "Q", float(tree.q_value[node_id]) if visited else None
        return "V", float(tree.v_value[node_id]) if visited else None

    def path(self, node_id: int) -> list[int]:
        """
        Return a list of node IDs from root -> <node_id>
        """

        # walk from leaf to root, then reverse
        path = [node_id]
        parent = self.tree.parent_id[node_id]

        while parent is not None:
            path.append(parent)
            parent = self.tree.parent_id[parent]

        return path[::-1]

    def tree_view(self) -> TreeView:
        """
        Return a tree_viewer.TreeView representation of the current POMDPPlanners arena tree
        """
        tree = self.tree
        view = TreeView()

        for node_id in self._node_ids():
            name, value = self._value(node_id)
            tooltip: list[tuple[str, str]] = [
                ("id", str(node_id)),
                ("visits", str(tree.visit_count[node_id])),
                (name, fmt(value, 3)),
            ]
            if tree.kind[node_id] == ACTION:
                tooltip.append(("reward", fmt(tree.immediate_reward[node_id], 3)))

            # each node is mapped to a tree_viewer.NodeView object
            view.add(
                NodeView(
                    id=node_id,
                    parent=tree.parent_id[node_id],
                    style=self._style(node_id),
                    label=self._label(node_id),
                    sublabel=f"{name}={fmt(value, 2)}",
                    order=float(node_id),
                    tooltip=tooltip,
                )
            )
        return view

    def tree_ready_event(self, log: str) -> Event:
        """
        Return the TREE_READY event for this tree, pointing at the chosen root action.
        """
        current = (
            self.best_action_id if self.best_action_id is not None else self.root_id
        )
        return Event(
            event=TREE_READY, log=log, current=current, path=self.path(current)
        )

    def summary_blocks(self) -> list[Block]:
        """
        Return the list of extra sidebar fields for the tree.

        Shown in the "Event" sidebar panel. Currently contains:
            - Total node count
            - Number of root visits (should match simulations-per-step)
            - A table showing names/visits/Q/reward for the action node children of the root
        """
        rows = [
            ("Nodes", str(len(self.tree))),
            ("Root visits", str(self.tree.visit_count[self.root_id])),
        ]

        blocks: list[Block] = [KV(rows=rows)]

        table = self._action_table(self.root_id)
        if table is not None:
            blocks.append(table)

        return blocks

    def _action_table(self, belief_id: int) -> Table | None:
        """
        Create a Table showing details of the action node children of an observation node.
        """
        tree = self.tree
        children = tree.children_ids[belief_id]
        if len(children) == 0:
            return None

        rows = [
            (
                self.format_action(tree.action[cid]),
                str(tree.visit_count[cid]),
                fmt(self._value(cid)[1], 3),
                fmt(tree.immediate_reward[cid], 3),
            )
            for cid in children
        ]

        # highlight the best action
        best = max(children, key=lambda cid: tree.q_value[cid])
        return Table(
            title="Actions",
            columns=("Action", "Visits", "Q", "Reward"),
            rows=rows,
            highlight_rows=(children.index(best),),
        )

    def _belief_table(self, action_id: int) -> Table | None:
        """
        Create a Table showing details of the observation node children of an action node.
        """
        tree = self.tree
        children = tree.children_ids[action_id]
        if len(children) == 0:
            return None

        rows = [
            (
                str(cid),
                self._label(cid),
                str(tree.visit_count[cid]),
                fmt(self._value(cid)[1], 3),
                fmt(tree.weight[cid], 3),
            )
            for cid in children
        ]

        return Table(
            title="Child beliefs",
            columns=("Node", "Label", "Visits", "V", "Weight"),
            rows=rows,
            max_height=300,
        )

    def node_info(self, node_id: int) -> NodeInfo:
        """
        Generate the content for the detailed node info panel in the viewer sidebar.

        This method is called when a node is clicked in the viewer.
        """
        tree = self.tree
        if not 0 <= node_id < len(tree):
            return NodeInfo(title=f"Node {node_id} not found")

        is_action = tree.kind[node_id] == ACTION
        name, value = self._value(node_id)
        rows: list[tuple[str, str]] = [
            ("Node", str(node_id)),
            ("Kind", "action" if is_action else "belief"),
            ("Depth", str(tree.depth(node_id))),
            ("Visits", str(tree.visit_count[node_id])),
            (name, fmt(value, 4)),
        ]
        blocks: list[Block] = []
        charts: Sequence[Chart] = ()

        if is_action:
            rows.append(("Action", str(tree.action[node_id])))
            rows.append(("Immediate reward", fmt(tree.immediate_reward[node_id], 4)))
            title = f"Action {self._label(node_id)}"
            table = self._belief_table(node_id)
        else:
            if node_id != self.root_id:
                rows.append(("Observation", fmt(tree.observation[node_id])))
                rows.append(("Weight", fmt(tree.weight[node_id], 4)))
            title = "Root belief" if node_id == self.root_id else f"Belief {node_id}"
            table = self._action_table(node_id)
            # the true state is only known at the root
            true_state = self.true_state if node_id == self.root_id else None
            charts, belief_blocks = belief_charts(tree.belief[node_id], true_state)
            blocks.extend(belief_blocks)

        rows.append(("Children", str(len(tree.children_ids[node_id]))))
        blocks.insert(0, KV(rows=rows))
        if table is not None:
            blocks.append(table)
        return NodeInfo(title=title, blocks=blocks, charts=charts)
