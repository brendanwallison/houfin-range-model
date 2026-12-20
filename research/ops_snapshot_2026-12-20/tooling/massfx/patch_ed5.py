import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
def R(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
R("('cover', 'Land cover (11 LUH classes)', '#4f9d69')", "('cover', 'Land cover', '#4f9d69')")
R("('urban', 'Urban and people (HYDE, BUI, LUH urban)', '#8e5ea2')", "('urban', 'People and buildings', '#8e5ea2')")
R("('mgmt', 'Land management (21 channels, de-clocked)', '#a8820f')", "('mgmt', 'Land management', '#a8820f')")
R("('moist', 'Climate: moisture', '#3d7ab8')", "('moist', 'Moisture', '#3d7ab8')")
R("('temp', 'Climate: temperature', '#d1495b')", "('temp', 'Temperature', '#d1495b')")
R("label='observation field R (not habitat)'", "label='Calibration correction'")
R("with the observation field R shown separately;", "with the calibration model's corrections shown separately (grey, hatched; they enter potential growth through the calibrated habitat field and change over 1940–1975 according to their prior);")
R("Interactions between families are small (|interaction| ≤ 0.005).", "The continent-wide trend of each management input is removed before the habitat field is trained, so management contributes only through change that differs between places. Interactions between families are small (|interaction| ≤ 0.005).")
open(p, 'w', encoding='utf-8').write(s); print('patched')
