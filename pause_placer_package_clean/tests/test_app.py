from app_pause_placer.adaptive_pauses import AdaptivePausePlacer

def test_basic_pause_insertion():
    paras = ["This is para one.", "This is para two with heading ## Title"]
    placer = AdaptivePausePlacer(min_gap_tokens=1)
    out = placer.insert_pauses_into_paragraphs(paras, lam=0.0)
    assert any("<PAUSE>" in p for p in out)
