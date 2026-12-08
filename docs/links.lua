-- Rewrite Org file links and static figure paths for Sphinx.
function Link(el)
  local target = el.target
  if not target or target:match("^https?://") or target:match("^mailto:") or target:match("^#") then
    return nil
  end
  target = target:gsub("^file:", "")
  target = target:gsub("%.org(#.*)$", ".html%1")
  target = target:gsub("%.org$", ".html")
  el.target = target
  return el
end

function Image(el)
  if el.src then
    el.src = el.src:gsub("^file:", "")
  end
  return el
end
