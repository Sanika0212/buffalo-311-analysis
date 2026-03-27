"""
Refresh the shared classification comparison CSV and PNG from saved metrics files.
"""

from __future__ import annotations

from classification_utils import update_comparison_table


def main() -> None:
    update_comparison_table()
    print("Classification comparison outputs refreshed.")


if __name__ == "__main__":
    main()
