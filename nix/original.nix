{ lib, writeShellApplication, pythonEnv, model }:

let
  rev = "b639846504cd82058351bd2db65da17c4a848b6c";
  hfRepo = "models--baidu--Unlimited-SVG";
in
writeShellApplication {
  name = "unlimited-svg-original";

  runtimeInputs = [ pythonEnv ];

  text = ''
    cache="''${UNLIMITED_SVG_CACHE:-''${XDG_CACHE_HOME:-$HOME/.cache}/unlimited-svg}"
    repo="$cache/hub/${hfRepo}"
    snap="$repo/snapshots/${rev}"

    # Build a small writable cache that points at the model in the Nix store.
    # This keeps the Hugging Face cache layout so the unmodified upstream
    # snapshot_download() call resolves the files offline.  Refresh the links
    # every run so an older cache cannot keep stale paths.
    mkdir -p "$snap" "$repo/refs"
    cp -f "${model}/hub/${hfRepo}/refs/main" "$repo/refs/main"
    for f in "${model}/hub/${hfRepo}/snapshots/${rev}"/*; do
      ln -sf "$f" "$snap/''${f##*/}"
    done

    export HF_HOME="$cache"
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_DISABLE_TELEMETRY=1
    export PYTHONDONTWRITEBYTECODE=1

    exec python ${../src/infer_hf.py} "$@"
  '';

  meta = with lib; {
    description = "Upstream Unlimited-SVG inference script (unmodified)";
    homepage = "https://huggingface.co/baidu/Unlimited-SVG";
    license = licenses.mit;
    platforms = [ "x86_64-linux" ];
    mainProgram = "unlimited-svg-original";
  };
}
