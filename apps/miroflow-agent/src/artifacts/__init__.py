# Copyright (c) 2025 MiroMind
# This source code is licensed under the MIT License.

"""
Artifact workspace module for persistent file-based outputs across refinement rounds.

An artifact workspace is a directory that persists across agent execution rounds,
allowing the agent to incrementally build structured outputs (tables, reports, data files)
rather than producing a single scalar answer.
"""

from .workspace import ArtifactWorkspace

__all__ = ["ArtifactWorkspace"]
