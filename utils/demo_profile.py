"""Strict YAML profiles shared by the independent demonstrations."""

import yaml


class ProfileLoader(yaml.SafeLoader):
    """Reject ambiguous duplicate YAML keys before applying any defaults."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML key in demo configuration")
        return mapping
