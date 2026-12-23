-- Older graphicx has no alt= key: drop the image alt text that pandoc 3.8 emits.
-- Before pandoc 3 this text is the figure caption, so it stays.
function Image(im)
  if PANDOC_VERSION[1] >= 3 then im.caption = {} end
  return im
end
