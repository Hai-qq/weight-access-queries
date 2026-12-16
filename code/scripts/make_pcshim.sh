#!/bin/sh
# 准备编辑者沙箱能执行的 shim 和独立的标准库解释器。
# 解释器复制到 /private/tmp：agy 的沙箱不让执行 /opt 下的 Python，Claude 的沙箱禁读家目录，
# 两边都放行 /private/tmp。客户端只用标准库，用 -I -S 运行，不加载任何 site-packages。
set -eu

scripts_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
shim_dir=/private/tmp/wspb-pcshim
py_dir=/private/tmp/wspb-pyshim-cpython
if [ ! -x "$py_dir/bin/python3" ]; then
    uv_python_dir="$(UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv python dir)"
    source_dir="$(ls -d "$uv_python_dir"/cpython-3.12.*-macos-aarch64-none | tail -n 1)"
    if [ -z "$source_dir" ]; then
        echo "找不到 uv 管理的 CPython 3.12（先运行 uv python install 3.12）" >&2
        exit 1
    fi
    cp -R "$source_dir" "$py_dir"
fi
"$py_dir/bin/python3" -I -S -B -c 'import sys; sys.exit("shim 解释器不应加载 site-packages") if any("site-packages" in p for p in sys.path) else None'
mkdir -p "$shim_dir/bin"
cp "$scripts_dir/../src/wspb/harness/pcrun_client.py" "$shim_dir/pcrun_client.py"
cat > "$shim_dir/bin/python3" <<'SH'
#!/bin/sh
exec /private/tmp/wspb-pyshim-cpython/bin/python3 -I -S -B -X utf8 /private/tmp/wspb-pcshim/pcrun_client.py "$@"
SH
cp "$shim_dir/bin/python3" "$shim_dir/bin/python"
chmod +x "$shim_dir/bin/python3" "$shim_dir/bin/python"
