"""Set the login: python -m figment.account. Also the way back in if the password is forgotten."""
import getpass
import os
import sys
from pathlib import Path

from .auth import MIN_PASSWORD, Account


def main():
    root = Path(os.environ.get("FIGMENT_DATA", Path(__file__).resolve().parent.parent / "data"))
    account = Account(root / "auth.json")
    current = account.load().get("user", "")
    user = input(f"Username{f' [{current}]' if current else ''}: ").strip() or current
    if not user:
        sys.exit("A username is needed.")
    password = getpass.getpass(f"Password (at least {MIN_PASSWORD} characters): ")
    if len(password) < MIN_PASSWORD:
        sys.exit(f"That is shorter than {MIN_PASSWORD} characters. Nothing changed.")
    if getpass.getpass("Same again: ") != password:
        sys.exit("Those did not match. Nothing changed.")
    account.set_login(user, password)
    print("Login saved. Any existing sessions have been signed out.")


if __name__ == "__main__":
    main()
