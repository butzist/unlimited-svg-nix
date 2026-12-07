{ lib, writeShellApplication, pythonEnv, model }:

writeShellApplication {
  name = "unlimited-svg";

  runtimeInputs = [ pythonEnv ];

  text = ''
    export UNLIMITED_SVG_MODEL="${model}/model"
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_DISABLE_TELEMETRY=1
    export PYTHONDONTWRITEBYTECODE=1

    exec python ${../src/unlimited_svg.py} "$@"
  '';

  meta = with lib; {
    description = "Convert raster images to editable SVGs with Baidu Unlimited-SVG";
    homepage = "https://huggingface.co/baidu/Unlimited-SVG";
    license = licenses.mit;
    platforms = [ "x86_64-linux" ];
    mainProgram = "unlimited-svg";
  };
}
