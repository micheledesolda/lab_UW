#!/usr/bin/env bash
# Uso: bash crea_zip_lab_uw.sh [repository] [cartella_di_destinazione]
# Include la copia di lavoro, anche con modifiche e file non tracciati.
# Esclude teeth_formula, storia Git, ambienti virtuali e cache.
set -euo pipefail

for zip_command in git zip unzip realpath mktemp date du; do
    command -v "$zip_command" >/dev/null || {
        printf 'Comando necessario non trovato: %s\n' "$zip_command" >&2
        exit 1
    }
done

if (( $# > 2 )); then
    printf 'Uso: bash %s [repository] [cartella_di_destinazione]\n' "$0" >&2
    exit 2
fi

repo_root=$(git -C "${1:-.}" rev-parse --show-toplevel)
repo_root=$(realpath -- "$repo_root")
repo_parent=$(dirname -- "$repo_root")
repo_name=$(basename -- "$repo_root")
output_dir=$(realpath -m -- "${2:-$repo_parent}")

# L'archivio resta fuori dalla repository e non puo' includere se stesso.
case "$output_dir/" in
    "$repo_root/"*)
        printf 'Scegli una destinazione esterna alla repository.\n' >&2
        exit 2
        ;;
esac

mkdir -p -- "$output_dir"
stamp=$(date +%Y%m%d_%H%M%S)
archive=$(mktemp "$output_dir/${repo_name}_current_${stamp}.XXXXXX.zip")
rm -- "$archive"  # zip richiede un archivio nuovo, non un file vuoto.
trap 'rm -f -- "$archive"' ERR

(
    cd -- "$repo_parent"
    zip -q -r -y "$archive" "$repo_name" -x \
        "$repo_name/lab_uw/teeth_formula" \
        "$repo_name/lab_uw/teeth_formula/*" \
        '*/.git' '*/.git/*' \
        '*/.venv' '*/.venv/*' '*/venv' '*/venv/*' \
        '*/__pycache__/*' '*/.pytest_cache/*' \
        '*/.mypy_cache/*' '*/.ruff_cache/*'
)

# Conserva revisione e stato Git nel commento dello ZIP, senza scrivere
# file nella repository. I link simbolici sono archiviati come link.
{
    printf 'lab_UW: copia di lavoro\nUTC: '
    date -u +%FT%TZ
    printf '\nHEAD: '
    git -C "$repo_root" rev-parse HEAD
    printf '\nBranch: '
    git -C "$repo_root" branch --show-current
    printf '\nStato Git (teeth_formula escluso):\n'
    git -C "$repo_root" status --short -- \
        . ':!lab_uw/teeth_formula' ':!lab_uw/teeth_formula/**'
} | zip -q -z "$archive"

unzip -tq "$archive"
trap - ERR
printf '\nZIP pronto da caricare:\n%s\n' "$archive"
du -h -- "$archive"
