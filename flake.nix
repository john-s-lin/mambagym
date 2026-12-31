{
  description = "Comparing denomamba-jax and denomamba-torch against RED-CNN for low-dose CT.";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs lib.systems.flakeExposed;
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          linuxLibPath = lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ];
          mkShell =
            project:
            pkgs.mkShell {
              packages = [
                pkgs.python314
                pkgs.uv
                pkgs.ty
                pkgs.ruff
              ];

              shellHook = ''
                unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
                export UV_PYTHON="${pkgs.python314}/bin/python"
                export UV_PYTHON_DOWNLOADS=never
                export UV_LINK_MODE=copy
                ${lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
                  export LD_LIBRARY_PATH="${linuxLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                ''}
                ${lib.optionalString (project != null) ''
                  export UV_PROJECT="$PWD/${project}"
                ''}
              '';
            };
        in
        {
          default = mkShell null;
          core = mkShell "core";
          torch = mkShell "backends/torch";
          jax = mkShell "backends/jax";
        }
      );
    };
}
