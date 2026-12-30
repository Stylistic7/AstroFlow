from dependency_graph import Graph, TaskDescriptor
from beartype import beartype


def chain(*nodes: TaskDescriptor) -> Graph:
    """Create a linear chain of graph dependencies."""
    return Graph({nodes[i + 1]: {nodes[i]} for i in range(len(nodes) - 1)})
