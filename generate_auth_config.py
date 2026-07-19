"""
Script to generate auth_config.yaml with bcrypt-hashed passwords.
Run once: python generate_auth_config.py
"""
import yaml
import bcrypt

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()

config = {
    "credentials": {
        "usernames": {
            "admin": {
                "name": "Administrator",
                "password": hash_password("admin123"),
                "role": "admin",
                "email": "admin@insighted.edu"
            },
            "counselor": {
                "name": "Jane Counselor",
                "password": hash_password("counselor123"),
                "role": "counselor",
                "email": "counselor@insighted.edu"
            }
        }
    },
    "cookie": {
        "name": "insighted_auth",
        "key": "insighted_super_secret_key_2024_xK9mPq",
        "expiry_days": 7
    },
    "preauthorized": {
        "emails": []
    }
}

with open("auth_config.yaml", "w") as f:
    yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

print("auth_config.yaml created with hashed passwords.")
print("   admin     / admin123")
print("   counselor / counselor123")
