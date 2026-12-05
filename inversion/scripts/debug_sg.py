#!/usr/bin/env python3
from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF

db = get_real_wyckoff_database()

print('SG 65 primitive multiplicities:')
for i, valid in enumerate(db.get_mask(65).numpy().astype(bool)):
    if valid:
        letter = IDX_TO_WYCKOFF[i]
        print(f'  {letter}: {db.get_primitive_multiplicity(65, letter)}')

print('\nSG 109 primitive multiplicities:')
for i, valid in enumerate(db.get_mask(109).numpy().astype(bool)):
    if valid:
        letter = IDX_TO_WYCKOFF[i]
        print(f'  {letter}: {db.get_primitive_multiplicity(109, letter)}')

print('\nSG 12 primitive multiplicities:')
for i, valid in enumerate(db.get_mask(12).numpy().astype(bool)):
    if valid:
        letter = IDX_TO_WYCKOFF[i]
        print(f'  {letter}: {db.get_primitive_multiplicity(12, letter)}')
