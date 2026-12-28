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
        in
        {
          default = pkgs.mkShell {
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
              uv sync
              . .venv/bin/activate
            '';
          };
        }
      );
    };
}
