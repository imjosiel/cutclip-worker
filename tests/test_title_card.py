from PIL import Image

from title_card import generate_title_card_png


def test_title_card_text_is_a_transparent_cutout_not_solid_text(tmp_path):
    """O PNG é composto sobre o vídeo com um overlay RGBA (ver ffmpeg_render.py) --
    a caixa precisa ficar opaca, mas as letras têm que ser um "buraco"
    transparente nela, deixando o vídeo aparecer através do texto. Alpha=255
    nas letras (texto preto sólido) já foi uma regressão real: visualmente
    parecido, mas sem o vídeo por trás."""
    out_path = tmp_path / "title.png"
    generate_title_card_png("Um Titulo Qualquer", out_path)

    img = Image.open(out_path)
    assert img.mode == "RGBA"

    pixels = img.load()
    w, h = img.size
    alphas = {pixels[x, y][3] for x in range(w) for y in range(h)}

    # Fundo (alpha=0) e caixa opaca (alpha=255) sempre existem; o ponto do
    # teste é que alpha=0 também aparece *dentro* da área da caixa -- ou seja,
    # existe alpha=0 que não é só o fundo transparente da imagem inteira.
    assert 0 in alphas
    assert 255 in alphas

    box_pixels = [
        pixels[x, y]
        for x in range(w)
        for y in range(h)
        if pixels[x, y][3] == 255  # dentro da região opaca (a caixa)
    ]
    assert box_pixels, "a caixa branca precisa existir"

    # Dentro do bounding box da região opaca, tem que haver pixels
    # transparentes (as letras recortadas) -- não só pixels opacos.
    opaque_xy = [
        (x, y) for x in range(w) for y in range(h) if pixels[x, y][3] == 255
    ]
    xs = [p[0] for p in opaque_xy]
    ys = [p[1] for p in opaque_xy]
    bx1, bx2, by1, by2 = min(xs), max(xs), min(ys), max(ys)

    transparent_holes_inside_box = [
        (x, y)
        for x in range(bx1, bx2 + 1)
        for y in range(by1, by2 + 1)
        if pixels[x, y][3] == 0
    ]
    assert transparent_holes_inside_box, (
        "as letras do título precisam ser um recorte transparente dentro da "
        "caixa opaca, não texto sólido"
    )
