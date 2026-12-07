{
  description = "Baidu Unlimited-SVG image-to-SVG inference, packaged with Nix";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" ];

      forAllSystems =
        f:
        nixpkgs.lib.genAttrs systems (
          system:
          f {
            inherit system;
            pkgs = import nixpkgs {
              inherit system;
              config.allowUnfree = true;
            };
          }
        );
    in
    {
      packages = forAllSystems (
        { pkgs, ... }:
        let
          model = pkgs.callPackage ./nix/model.nix { };
          pythonEnv = pkgs.callPackage ./nix/python-env.nix { };
          original = pkgs.callPackage ./nix/original.nix { inherit model pythonEnv; };
          cli = pkgs.callPackage ./nix/cli.nix { inherit model pythonEnv; };
          gguf = pkgs.callPackage ./nix/gguf.nix { };
          rust = pkgs.callPackage ./nix/rust.nix { inherit gguf; };
        in
        {
          inherit model original cli gguf rust;
          python-env = pythonEnv;
          default = cli;
        }
      );

      apps = forAllSystems ({ system, ... }: {
        original = {
          type = "app";
          program = "${self.packages.${system}.original}/bin/unlimited-svg-original";
          meta.description = "Upstream Unlimited-SVG inference script (unmodified)";
        };
        cli = {
          type = "app";
          program = "${self.packages.${system}.cli}/bin/unlimited-svg";
          meta.description = "Improved Unlimited-SVG command line";
        };
        rust = {
          type = "app";
          program = "${self.packages.${system}.rust}/bin/unlimited-svg-rs";
          meta.description = "Quantized GGUF / llama.cpp Unlimited-SVG command line";
        };
        default = self.apps.${system}.cli;
      });

      devShells = forAllSystems ({ pkgs, ... }: {
        default = pkgs.mkShell {
          packages = [
            (pkgs.callPackage ./nix/python-env.nix { })
            pkgs.uv
          ];
        };
      });
    };
}
