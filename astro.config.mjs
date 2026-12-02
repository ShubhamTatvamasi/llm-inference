// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

/** Add the table associations Markdown cannot express: column scopes and first-column row headers. */
function rehypeTableHeaders() {
  /** @param {import('hast').Root} tree */
  return (tree) => {
    /** @param {import('hast').Nodes} node @param {string} [section] */
    const visit = (node, section = '') => {
      if (node.type !== 'root' && node.type !== 'element') return;
      if (node.type === 'element') {
        if (node.tagName === 'thead' || node.tagName === 'tbody') section = node.tagName;
        if (node.tagName === 'tr' && section === 'tbody') {
          const first = node.children.find((child) => child.type === 'element');
          if (first && (first.tagName === 'td' || first.tagName === 'th')) {
            first.tagName = 'th'; first.properties ??= {}; first.properties.scope = 'row';
          }
        }
        if (node.tagName === 'th' && section) {
          node.properties ??= {};
          node.properties.scope = section === 'thead' ? 'col' : 'row';
        }
      }
      for (const child of node.children) visit(child, section);
    };
    visit(tree);
  };
}

// The site is served from https://shubhamtatvamasi.com/<BASE>/
// BASE must match the GitHub repository name (GitHub Pages project site).
const BASE = '/llm-inference';

export default defineConfig({
  site: 'https://shubhamtatvamasi.com',
  base: BASE,
  trailingSlash: 'always',
  integrations: [mdx()],
  markdown: {
    processor: unified({ remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex, rehypeTableHeaders] }),
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark-default' }, defaultColor: 'dark' },
  },
});
