#!/usr/bin/env python3
from wyckoff_database_real import get_real_wyckoff_database

db = get_real_wyckoff_database()

# Check problematic SGs
for sg in [65, 109, 12, 71, 216, 225, 63]:
    symbol = db.get_space_group_symbol(sg)
    z = db.get_centering_factor(sg)
    print(f"SG {sg:3d}: symbol='{symbol}' Z={z}")

# Also check what raw_db gives us
print("\nRaw db inspection:")
for sg in [65, 109, 12]:
    sg_str = str(sg)
    if sg_str in db.raw_db:
        obj = db.raw_db[sg_str]
        print(f"SG {sg}: type={type(obj)}, attrs={[a for a in dir(obj) if not a.startswith('_')]}")
        print(f"  str='{str(obj)}'")
        if hasattr(obj, 'symbol'):
            print(f"  symbol='{obj.symbol}'")
        if hasattr(obj, 'short_name'):
            print(f"  short_name='{obj.short_name}'")
        if hasattr(obj, 'hermann_mauguin'):
            print(f"  hermann_mauguin='{obj.hermann_mauguin}'")
    else:
        print(f"SG {sg}: not in raw_db")
