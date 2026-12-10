"""
    Base node class

    The node classes use ``__slots__`` and a single shared empty ``attrs``
    dict: large graphs carry millions of nodes that are created without
    attributes, and a per-instance ``__dict__`` plus an empty ``attrs`` dict
    would waste well over a hundred bytes per node. Nothing ever mutates
    ``attrs`` (it is written once at creation and only read), so sharing the
    empty dict is safe; ``__slots__`` keeps deepcopy/pickle working through
    the standard ``__reduce_ex__`` protocol.
"""

# Shared empty attrs dict for nodes created without attributes.
_EMPTY_ATTRS: dict = {}


class Node():
    __slots__ = ("id", "attrs")

    def __init__(self, idx, **attrs):
        self.id = idx
        self.attrs = attrs if attrs else _EMPTY_ATTRS

    def __hash__(self):
        return hash(str(self))

    def get_id(self):
        return self.id


class ItemNode(Node):
    __slots__ = ()

    def __init__(self, idx, **attrs):
        super().__init__(idx, **attrs)

    def __str__(self):
        return f'Item({self.id})'

    def __repr__(self):
        return str(self)

    def __hash__(self):
        return super().__hash__()

    def __eq__(self, other):
        if isinstance(self, ItemNode) and isinstance(other, ItemNode):
            return self.id == other.id
        return False


class UserNode(Node):
    __slots__ = ()

    def __init__(self, idx, **attrs):
        super().__init__(idx, **attrs)

    def __str__(self):
        return f'User({self.id})'

    def __repr__(self):
        return str(self)

    def __hash__(self):
        return super().__hash__()

    def __eq__(self, other):
        if isinstance(self, UserNode) and isinstance(other, UserNode):
            return self.id == other.id
        return False


class PropertyNode(Node):
    __slots__ = ("property_type",)

    def __init__(self, idx, property_type, **attrs):
        super().__init__(idx, **attrs)
        self.property_type = property_type

    def __str__(self):
        return f'Property({self.id}, {self.property_type})'

    def __repr__(self):
        return str(self)

    def __hash__(self):
        return super().__hash__()

    def __eq__(self, other):
        if isinstance(self, PropertyNode) and isinstance(other, PropertyNode) and self.property_type == other.property_type:
            return self.id == other.id
        return False

    def get_property_type(self):
        return self.property_type