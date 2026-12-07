{ pkgs, lib }:

let
  python = pkgs.python312.override {
    packageOverrides = self: super: {
      # Use the prebuilt CUDA wheels from download.pytorch.org.  These are
      # binary wheels linked against the CUDA packages in nixpkgs, so they work
      # on Blackwell / RTX 50 series GPUs without rebuilding PyTorch.
      torch = self.torch-bin;
      torchvision = self.torchvision-bin;

      # The model card pins these versions; newer releases removed APIs used by
      # the remote code shipped in baidu/Unlimited-SVG.
      transformers = self.callPackage ./python/transformers.nix { };
      tokenizers = self.callPackage ./python/tokenizers.nix { };
      huggingface-hub = self.callPackage ./python/huggingface-hub.nix { };
      accelerate = self.callPackage ./python/accelerate.nix { };
      easydict = self.callPackage ./python/easydict.nix { };
    };
  };
in
python.withPackages (ps: with ps; [
  torch-bin
  torchvision-bin
  transformers
  tokenizers
  huggingface-hub
  accelerate
  safetensors
  pillow
  einops
  addict
  easydict
  requests
  tqdm
  numpy
  regex
  pyyaml
])
