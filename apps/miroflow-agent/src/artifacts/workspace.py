# Copyright (c) 2025 MiroMind
# This source code is licensed under the MIT License.

"""
Artifact workspace for persistent file-based outputs across refinement rounds.

The workspace is a local directory that survives across agent rounds. Between rounds,
the conversation history is discarded but the artifact files remain intact. Each new
round receives the current workspace state, allowing the agent to refine and extend
its outputs incrementally.

For sandboxed execution (E2B), artifacts are synced:
  - Round start: upload workspace files → sandbox
  - Round end:   download sandbox files → workspace
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class ArtifactWorkspace:
    """
    Manages a persistent artifact directory for a single task.

    The workspace directory persists across refinement rounds. Files written
    by the agent in one round are available in the next.

    Attributes:
        root: The workspace directory path.
        task_id: The associated task identifier.
    """

    def __init__(self, root: str | Path, task_id: str):
        self.root = Path(root)
        self.task_id = task_id
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Listing / inspection
    # ------------------------------------------------------------------

    def list_files(self, relative: bool = True) -> list[str]:
        """Return a sorted list of files in the workspace.

        Args:
            relative: If True, paths are relative to the workspace root.
        """
        files = []
        for dirpath, _, filenames in os.walk(self.root):
            for fname in filenames:
                full = Path(dirpath) / fname
                if relative:
                    files.append(str(full.relative_to(self.root)))
                else:
                    files.append(str(full))
        return sorted(files)

    def is_empty(self) -> bool:
        return len(self.list_files()) == 0

    def file_count(self) -> int:
        return len(self.list_files())

    # ------------------------------------------------------------------
    # Reading / writing helpers
    # ------------------------------------------------------------------

    def read_file(self, relative_path: str) -> Optional[str]:
        """Read a text file from the workspace. Returns None if not found."""
        fpath = self.root / relative_path
        if not fpath.is_file():
            return None
        return fpath.read_text(encoding="utf-8")

    def write_file(self, relative_path: str, content: str) -> Path:
        """Write a text file into the workspace, creating parent dirs as needed."""
        fpath = self.root / relative_path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
        return fpath

    def write_bytes(self, relative_path: str, data: bytes) -> Path:
        """Write binary data into the workspace."""
        fpath = self.root / relative_path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(data)
        return fpath

    def get_absolute_path(self, relative_path: str) -> Path:
        return self.root / relative_path

    # ------------------------------------------------------------------
    # Task-description injection
    # ------------------------------------------------------------------

    def build_context_block(self) -> str:
        """Build a text block describing the workspace state for injection
        into the agent's task description.

        If the workspace is empty, instructs the agent to create artifacts.
        Otherwise, lists existing files and tells the agent to refine them.
        """
        files = self.list_files()
        lines = []
        lines.append("")
        lines.append("=" * 60)
        lines.append("ARTIFACT WORKSPACE")
        lines.append("=" * 60)
        lines.append(f"Workspace path: {self.root}")
        lines.append("")

        if not files:
            lines.append("The workspace is currently empty.")
            lines.append("Create your output files in the workspace directory above.")
        else:
            lines.append(f"The workspace contains {len(files)} file(s):")
            for f in files:
                fpath = self.root / f
                size = fpath.stat().st_size
                lines.append(f"  - {f}  ({size:,} bytes)")
            lines.append("")
            lines.append(
                "These files were produced in previous rounds. "
                "Review them, then refine, extend, or correct as needed."
            )
            lines.append(
                "You may read these files using the sandbox tools. "
                "They have been uploaded to the sandbox at /home/user/artifacts/"
            )

        lines.append("=" * 60)
        lines.append("")
        return "\n".join(lines)

    def build_summary_prompt(self, task_description: str) -> str:
        """Build the end-of-round summarize prompt for artifact mode.

        Instead of asking for \\boxed{}, instructs the agent to finalize
        its artifacts and describe what was accomplished.
        """
        files = self.list_files()

        prompt = (
            "Summarize the work done in this round.\n\n"
            "The original task is repeated here for reference:\n\n"
            f'"{task_description}"\n\n'
        )

        if files:
            prompt += (
                "Current artifact files:\n"
                + "\n".join(f"  - {f}" for f in files)
                + "\n\n"
            )

        prompt += (
            "If you have gathered new information, write or update the "
            "appropriate files in the artifact workspace using the sandbox tools.\n\n"
            "After updating the files, provide a brief status report:\n"
            "1. What was accomplished this round\n"
            "2. What data was added or changed\n"
            "3. What gaps remain (if any)\n\n"
            "Do NOT use \\boxed{} format. The artifact files ARE the answer.\n"
            "Do NOT call any search or scraping tools — only write to files "
            "based on information already gathered."
        )
        return prompt

    # ------------------------------------------------------------------
    # Sandbox sync helpers
    # ------------------------------------------------------------------

    SANDBOX_ARTIFACTS_DIR = "/home/user/artifacts"

    async def upload_to_sandbox(self, sandbox_id: str, tool_manager) -> list[str]:
        """Upload all workspace files to the sandbox.

        Args:
            sandbox_id: The E2B sandbox ID.
            tool_manager: The ToolManager instance to execute upload calls.

        Returns:
            List of uploaded file paths in the sandbox.
        """
        uploaded = []
        files = self.list_files()
        if not files:
            return uploaded

        # Create the artifacts directory in sandbox
        await tool_manager.execute_tool_call(
            server_name="tool-python",
            tool_name="run_command",
            arguments={
                "command": f"mkdir -p {self.SANDBOX_ARTIFACTS_DIR}",
                "sandbox_id": sandbox_id,
            },
        )

        for rel_path in files:
            local_path = str(self.root / rel_path)
            sandbox_dir = os.path.join(
                self.SANDBOX_ARTIFACTS_DIR, os.path.dirname(rel_path)
            )
            if sandbox_dir != self.SANDBOX_ARTIFACTS_DIR:
                await tool_manager.execute_tool_call(
                    server_name="tool-python",
                    tool_name="run_command",
                    arguments={
                        "command": f"mkdir -p {sandbox_dir}",
                        "sandbox_id": sandbox_id,
                    },
                )

            result = await tool_manager.execute_tool_call(
                server_name="tool-python",
                tool_name="upload_file_from_local_to_sandbox",
                arguments={
                    "sandbox_id": sandbox_id,
                    "local_file_path": local_path,
                    "sandbox_file_path": sandbox_dir,
                },
            )
            if "error" not in str(result).lower():
                uploaded.append(os.path.join(sandbox_dir, os.path.basename(rel_path)))
                logger.info(f"Uploaded artifact {rel_path} to sandbox")
            else:
                logger.warning(f"Failed to upload artifact {rel_path}: {result}")

        return uploaded

    async def download_from_sandbox(self, sandbox_id: str, tool_manager) -> list[str]:
        """Download all files from the sandbox artifacts directory back to workspace.

        Args:
            sandbox_id: The E2B sandbox ID.
            tool_manager: The ToolManager instance to execute download calls.

        Returns:
            List of downloaded file relative paths.
        """
        downloaded = []

        # List files in sandbox artifacts dir
        result = await tool_manager.execute_tool_call(
            server_name="tool-python",
            tool_name="run_command",
            arguments={
                "command": f"find {self.SANDBOX_ARTIFACTS_DIR} -type f 2>/dev/null || echo ''",
                "sandbox_id": sandbox_id,
            },
        )

        result_str = (
            str(result.get("result", "")) if isinstance(result, dict) else str(result)
        )

        # Parse the file listing from sandbox
        sandbox_files = []
        for line in result_str.split("\n"):
            line = line.strip()
            if line.startswith(self.SANDBOX_ARTIFACTS_DIR + "/") and line:
                sandbox_files.append(line)

        if not sandbox_files:
            logger.info("No artifact files found in sandbox")
            return downloaded

        for sandbox_path in sandbox_files:
            rel_path = os.path.relpath(sandbox_path, self.SANDBOX_ARTIFACTS_DIR)

            dl_result = await tool_manager.execute_tool_call(
                server_name="tool-python",
                tool_name="download_file_from_sandbox_to_local",
                arguments={
                    "sandbox_id": sandbox_id,
                    "sandbox_file_path": sandbox_path,
                    "local_filename": os.path.basename(sandbox_path),
                },
            )

            dl_str = (
                str(dl_result.get("result", ""))
                if isinstance(dl_result, dict)
                else str(dl_result)
            )

            # Extract the local path from the download result
            if "downloaded successfully to:" in dl_str.lower():
                # Parse the local path from the result message
                local_tmp_path = dl_str.split(":")[-1].strip()
                if os.path.exists(local_tmp_path):
                    # Move from tmpfiles to workspace
                    dest = self.root / rel_path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_tmp_path, dest)
                    downloaded.append(rel_path)
                    logger.info(f"Downloaded artifact {rel_path} from sandbox")

        return downloaded

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def clear(self):
        """Remove all files from the workspace."""
        if self.root.exists():
            shutil.rmtree(self.root)
            self.root.mkdir(parents=True, exist_ok=True)
