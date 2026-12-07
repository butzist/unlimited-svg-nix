{ lib, buildPythonPackage, fetchurl, filelock, huggingface-hub, numpy, packaging, pyyaml, regex, requests, safetensors, tokenizers, tqdm }:

buildPythonPackage rec {
  pname = "transformers";
  version = "4.46.3";
  format = "wheel";

  src = fetchurl {
    url = "https://files.pythonhosted.org/packages/51/51/b87caa939fedf307496e4dbf412f4b909af3d9ca8b189fc3b65c1faa456f/transformers-4.46.3-py3-none-any.whl";
    sha256 = "a12ef6f52841fd190a3e5602145b542d03507222f2c64ebb7ee92e8788093aef";
  };

  dependencies = [
    filelock
    huggingface-hub
    numpy
    packaging
    pyyaml
    regex
    requests
    safetensors
    tokenizers
    tqdm
  ];

  doCheck = false;
  pythonImportsCheck = [ "transformers" ];

  meta = with lib; {
    description = "State-of-the-art Machine Learning for JAX, PyTorch and TensorFlow";
    homepage = "https://huggingface.co/docs/transformers";
    license = licenses.asl20;
    platforms = platforms.linux;
  };
}
