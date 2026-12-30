# Leave room for other builds and foreground work. Ask the build host each
# time, falling back to one job if its processor count is unavailable.
filo_build_jobs() {
    cores=$("$@" 2>/dev/null || echo 1)
    case "$cores" in
        ''|*[!0-9]*) cores=1 ;;
    esac
    jobs=$((cores / 4))
    if [ "$jobs" -lt 1 ]; then jobs=1; fi
    echo "$jobs"
}
