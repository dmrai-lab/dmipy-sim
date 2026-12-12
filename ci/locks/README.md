# CI dependency locks

The workflows install the indexed packages from hash-verified wheels. This prevents a source distribution from starting an isolated build with unpinned tools.
Each file includes the runtime and build dependencies for its lane. Add any
third-party dependencies introduced by a project or a pinned sibling to the
lane's input before regenerating the lock. Keep the CPU Torch index and the
NumPy floor or reference versions selected by their respective lanes.

Regenerate from the repository root with the command listed in the lock's
header. Editable projects and source installs use the build tools from the lock.
