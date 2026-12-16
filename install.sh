#!/usr/bin/env bash
# One-click installer for ascend-kernel-opt-skill
#
# Supports:
#   - Antigravity / OpenCode global skills : ~/.agents/skills/ascend-kernel-opt
#   - Workspace-local skills               : ./.agents/skills/ascend-kernel-opt
#   - Antigravity native plugin            : ~/.gemini/config/plugins/ascend-kernel-opt-skill
#   - Claude Code skills                   : ~/.claude/skills/ascend-kernel-opt
#   - Codex skills                         : ~/.codex/skills/ascend-kernel-opt
#   - Custom destination directory         : --target <dir>
#
# Examples:
#   ./install.sh                    # Default: install to ~/.agents/skills/
#   ./install.sh --agy-plugin       # Install as an Antigravity plugin
#   ./install.sh --workspace        # Install into current project's .agents/skills/
#   ./install.sh --claude --codex   # Install into Claude Code and Codex
#   ./install.sh --all              # Install to all detected/standard agent paths
#   ./install.sh --symlink          # Symlink instead of copying (great for contributors!)
#   ./install.sh --uninstall        # Remove installed skill/plugin copies

set -euo pipefail

SKILL_NAME="ascend-kernel-opt"
PLUGIN_NAME="ascend-kernel-opt-skill"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_SRC="${SCRIPT_DIR}/skills/${SKILL_NAME}"

MODE_SYMLINK=0
MODE_UNINSTALL=0
MODE_PRINT_MCP=0
KB_REPO_PATH=""
KB_AUTHOR=""
TARGETS=()
PLUGIN_TARGETS=()

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Targets (default if none specified: --global):
  --global          Install skill to ~/.agents/skills/ (Antigravity / OpenCode / Agent Skills standard)
  --workspace       Install skill to ./.agents/skills/ (current working directory)
  --agy-plugin      Install full repo as Antigravity plugin (~/.gemini/config/plugins/)
  --claude          Install skill to ~/.claude/skills/
  --codex           Install skill to ~/.codex/skills/
  --all             Install to --global, --agy-plugin, --claude, and --codex
  --target <dir>    Install skill into a custom skills directory (<dir>/ascend-kernel-opt)

Team Live KB / MCP Options (Option A: private data repo decoupled from skill repo):
  --kb-repo <dir>   Bind your cloned private team KB repo (~/.config/ascend-kernel-opt/config.json)
  --author <name>   Set your contributor handle for live team KB cards and board shards
  --print-mcp       Print ready-to-paste MCP server configs for Antigravity, Claude Code, Codex, OpenCode, Cursor

Options:
  --symlink         Create symlinks back to this repo instead of copying (ideal for live development)
  --uninstall       Uninstall from the selected target(s)
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --global)      TARGETS+=("${HOME}/.agents/skills") ;;
    --workspace)   TARGETS+=("$(pwd)/.agents/skills") ;;
    --agy-plugin)  PLUGIN_TARGETS+=("${HOME}/.gemini/config/plugins") ;;
    --claude)      TARGETS+=("${HOME}/.claude/skills") ;;
    --codex)       TARGETS+=("${HOME}/.codex/skills") ;;
    --all)
      TARGETS+=("${HOME}/.agents/skills" "${HOME}/.claude/skills" "${HOME}/.codex/skills")
      PLUGIN_TARGETS+=("${HOME}/.gemini/config/plugins")
      ;;
    --target)
      shift
      if [[ $# -eq 0 ]]; then
        echo "[ERROR] --target requires a directory path" >&2
        exit 1
      fi
      TARGETS+=("$1")
      ;;
    --kb-repo)
      shift
      if [[ $# -eq 0 ]]; then
        echo "[ERROR] --kb-repo requires a directory path" >&2
        exit 1
      fi
      KB_REPO_PATH="$1"
      ;;
    --author)
      shift
      if [[ $# -eq 0 ]]; then
        echo "[ERROR] --author requires a contributor handle" >&2
        exit 1
      fi
      KB_AUTHOR="$1"
      ;;
    --print-mcp)   MODE_PRINT_MCP=1 ;;
    --symlink)     MODE_SYMLINK=1 ;;
    --uninstall)   MODE_UNINSTALL=1 ;;
    -h|--help)     usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
  shift
done

if [[ ${#TARGETS[@]} -eq 0 && ${#PLUGIN_TARGETS[@]} -eq 0 ]]; then
  TARGETS+=("${HOME}/.agents/skills")
fi

if [[ ! -d "${SKILL_SRC}" || ! -f "${SKILL_SRC}/SKILL.md" ]]; then
  echo "[ERROR] Skill source not found at: ${SKILL_SRC}" >&2
  echo "        Run install.sh from inside the cloned ascend-kernel-opt-skill repository." >&2
  exit 1
fi

install_item() {
  local src="$1"
  local dst_parent="$2"
  local name="$3"
  local dst="${dst_parent}/${name}"

  if [[ "${MODE_UNINSTALL}" -eq 1 ]]; then
    if [[ -e "${dst}" || -L "${dst}" ]]; then
      rm -rf "${dst}"
      echo "[REMOVED] ${dst}"
    else
      echo "[SKIP]    Not installed: ${dst}"
    fi
    return
  fi

  mkdir -p "${dst_parent}"
  rm -rf "${dst}"

  if [[ "${MODE_SYMLINK}" -eq 1 ]]; then
    ln -s "${src}" "${dst}"
    echo "[LINKED]  ${dst} -> ${src}"
  else
    cp -R "${src}" "${dst}"
    rm -rf "${dst}/.git"
    echo "[COPIED]  ${dst}"
  fi
}

echo "=== ascend-kernel-opt-skill installer ==="
for parent in "${TARGETS[@]}"; do
  install_item "${SKILL_SRC}" "${parent}" "${SKILL_NAME}"
done

for parent in "${PLUGIN_TARGETS[@]}"; do
  install_item "${SCRIPT_DIR}" "${parent}" "${PLUGIN_NAME}"
done

print_mcp_configs() {
  local mcp_script="${SKILL_SRC}/scripts/kb_mcp_server.py"
  local kb_display="${KB_REPO_PATH:-/path/to/your-private-team-kb}"
  if [[ -n "${KB_REPO_PATH}" && -d "${KB_REPO_PATH}" ]]; then
    kb_display="$(cd "${KB_REPO_PATH}" && pwd)"
  fi

  cat <<EOF

=== Team Live KB MCP Configuration (Zero-Dependency Python Stdio) ===

1) Antigravity (mcp_config.json) / Cursor (.cursor/mcp.json) / Claude Desktop:
{
  "mcpServers": {
    "ascend-kernel-opt-kb": {
      "command": "python3",
      "args": ["${mcp_script}"],
      "env": {
        "ASCEND_KB_REPO": "${kb_display}"
      }
    }
  }
}

2) Claude Code (one-liner):
  claude mcp add ascend-kernel-opt-kb -e ASCEND_KB_REPO="${kb_display}" -- python3 "${mcp_script}"

3) Codex (~/.codex/config.toml):
[mcp_servers.ascend-kernel-opt-kb]
command = "python3"
args = ["${mcp_script}"]
[mcp_servers.ascend-kernel-opt-kb.env]
ASCEND_KB_REPO = "${kb_display}"

4) OpenCode (opencode.json):
{
  "mcp": {
    "ascend-kernel-opt-kb": {
      "type": "local",
      "command": ["python3", "${mcp_script}"],
      "environment": {
        "ASCEND_KB_REPO": "${kb_display}"
      }
    }
  }
}
EOF
}

if [[ "${MODE_UNINSTALL}" -eq 0 ]]; then
  if [[ -n "${KB_REPO_PATH}" ]]; then
    echo ""
    echo "Configuring live team KB pointer..."
    CFG_ARGS=(configure --kb-repo "${KB_REPO_PATH}")
    if [[ -n "${KB_AUTHOR}" ]]; then
      CFG_ARGS+=(--author "${KB_AUTHOR}")
    fi
    python3 "${SKILL_SRC}/scripts/kb_sync.py" "${CFG_ARGS[@]}"
  fi

  if [[ "${MODE_PRINT_MCP}" -eq 1 ]]; then
    print_mcp_configs
  fi

  echo ""
  echo "Done! Your AI agent will automatically discover '${SKILL_NAME}' on Ascend kernel tasks."
  echo "Quick check on an Ascend NPU host:"
  echo "  bash \"${SKILL_SRC}/scripts/discover_cann_sdk.sh\""
  if [[ "${MODE_PRINT_MCP}" -eq 0 ]]; then
    echo "To connect this agent to your team's private live experience KB via MCP:"
    echo "  ./install.sh --kb-repo <cloned-private-kb-dir> --author <handle> --print-mcp"
  fi
fi
