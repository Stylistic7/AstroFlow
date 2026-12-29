// What a page about one object shows: its image, its workflow graph, or (a
// stack) its runs. Chosen with the view pill in the breadcrumb bar and kept
// in the URL as `?view=graph`, so a reload and a shared link show the same
// thing; the image is the default and writes nothing.
import { createPortal } from 'react-dom';
import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';

export const VIEW_LABELS = { image: 'Image', runs: 'Runs', graph: 'Graph' };

export function usePageView(offered) {
  const [search, setSearch] = useSearchParams();
  const asked = search.get('view');
  const view = offered.includes(asked) ? asked : 'image';
  const setView = (next) => {
    const params = new URLSearchParams(search);
    if (next === 'image') params.delete('view'); else params.set('view', next);
    setSearch(params);
  };
  return [view, setView];
}

// The page's own tools, drawn in the breadcrumb bar (`AstroFlowBreadcrumbs`
// leaves a slot for them): the page keeps their state, and no row of the page
// is spent on them.
export const PAGE_TOOLS = 'page-tools';

export function PageTools({ children }) {
  const [slot, setSlot] = useState(null);
  useEffect(() => setSlot(document.getElementById(PAGE_TOOLS)), []);
  return slot ? createPortal(children, slot) : null;
}
