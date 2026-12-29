#!/bin/bash
set -e

case "$(uname -s)" in
    Darwin*)
        os="macOS"; python=python3; bin_dir="bin" ;;
    Linux*)
        os="Linux"; python=python3; bin_dir="bin" ;;
    CYGWIN*|MINGW*|MSYS*)
        os="Windows"; python=python; bin_dir="Scripts" ;;
    *)
        echo "Unknown OS" >&2; exit 1 ;;
esac

echo "Running on: $os"

if [ -d ".venv" ]; then
    venv_dir=".venv"
    echo ".venv already exists"
elif [ -d "venv" ]; then
    venv_dir="venv"
    echo "venv already exists"
else
    venv_dir="venv"
    echo "Creating Python venv..."
    "$python" -m venv "$venv_dir"
fi

source "$venv_dir/$bin_dir/activate"

pip install -r requirements.txt

touch .gitignore .env

for entry in "venv/" ".venv/" ".env"; do
    grep -qxF "$entry" .gitignore || echo "$entry" >> .gitignore
done