import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from Splock import Splock


def main():
    system = Splock()

    while True:
        print("\n1) List users")
        print("2) Add user")
        print("3) Authenticate user")
        print("4) Remove user")
        print("5) Quit")
        choice = input("> ").strip()

        if choice == "1":
            print("Registered users:", system.store.list_users() or "(none)")
        elif choice == "2":
            uid = input("User ID: ").strip()
            system.add_user(uid, num_prompts=5, seconds=3.0)
        elif choice == "3":
            uid = input("User ID: ").strip()
            system.authenticate(uid, num_prompts=1, seconds=3.0)
        elif choice == "4":
            uid = input("User ID: ").strip()
            system.remove_user(uid)
        elif choice == "5":
            print("Exiting.")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
