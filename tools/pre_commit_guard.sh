#!/bin/bash
# Pre-commit guard: refuses a commit that would publish a secret, a cluster or local-user path, a weight file or a very large file.
# Install once per clone:   cp tools/pre_commit_guard.sh .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
# Bypass for one commit (only when you are sure):   git commit --no-verify
# It never prints a secret: it names the file and the kind of finding, and the key of secrets.env whose value was found.
top="$(git rev-parse --show-toplevel)" || exit 0
cd "$top" || exit 0
fail=0
say() { echo "[pre-commit guard] $*" >&2; fail=1; }

# 1. files that must never be committed
while IFS= read -r f; do
    case "$f" in
        secrets.env|*/secrets.env|*.env) say "$f is a secrets file: it must stay untracked" ;;
        *.pt|*.pth|*.ckpt|*.safetensors|weights/*|wandb/*) say "$f is a weight or run file" ;;
    esac
    sz=$(git cat-file -s ":$f" 2>/dev/null || echo 0)
    [ "$sz" -gt 5242880 ] && say "$f is larger than 5 MB ($((sz / 1048576)) MB)"
done < <(git diff --cached --name-only --diff-filter=AM)

# 2. what the staged changes add
added="$(mktemp)"; trap 'rm -f "$added"' EXIT
git diff --cached -U0 --diff-filter=AM | grep -E '^\+' | grep -vE '^\+\+\+' > "$added"
if grep -Eq 'hf_[A-Za-z0-9]{30,}|WANDB_API_KEY=.?[0-9a-f]{40}|^\+[[:space:]]*#SBATCH[[:space:]]+--mail-user=' "$added"; then say "an added line looks like a token, a W&B key or a mail directive"; fi
if grep -Fq '/gp''fs/' "$added"; then say "an added line contains a cluster path: move it into secrets.env and read it from a variable"; fi
if grep -Fq '/Us''ers/' "$added"; then say "an added line contains a local-user path"; fi

# 3. the real values of secrets.env, by exact match
if [ -f secrets.env ]; then
    while IFS= read -r line; do
        key="${line%%=*}"; val="${line#*=}"
        case "$key" in ''|\#*) continue ;; esac
        val="${val%%  #*}"; val="${val%\'}"; val="${val#\'}"; val="${val%\"}"; val="${val#\"}"
        [ "${#val}" -ge 6 ] || continue
        if grep -Fq -- "$val" "$added"; then say "an added line contains the value of $key from secrets.env"; fi
    done < secrets.env
fi

if [ "$fail" -ne 0 ]; then
    echo "[pre-commit guard] commit refused (git commit --no-verify bypasses this check)." >&2
    exit 1
fi
exit 0
